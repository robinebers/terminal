"""Builds public/assets/credits.json (shown in the game) from the curated list below plus the licence tables in docs/research/licenses."""
import json, os, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
I = lambda what, author, licence, url=None, note=None: {k: v for k, v in dict(what=what, author=author, licence=licence, url=url, note=note).items() if v}
OSM, SEN = '© OpenStreetMap contributors', 'Contains modified Copernicus Sentinel data'
sections = [
    ('Map and terrain', [
        I('Buildings, roads, coastline: Dubai, Grand Canyon, Khumbu, Giza and Cairo', 'OpenStreetMap contributors', 'ODbL 1.0', 'https://www.openstreetmap.org/copyright', 'The vector files in this game are derived databases and stay under the ODbL'),
        I('Building footprints missing from OpenStreetMap, Dubai and Cairo', 'Microsoft; Google Open Buildings; Overture Maps Foundation', 'ODbL 1.0 and CC BY 4.0', 'https://github.com/microsoft/GlobalMLBuildingFootprints'),
        I('Swiss Alps: imagery, elevation, buildings, roads, names', '© swisstopo', 'Open Government Data', 'https://www.swisstopo.admin.ch', 'SWISSIMAGE, swissALTI3D, swissSURFACE3D, swissBUILDINGS3D, swissTLM3D, DHM25'),
        I('Grand Canyon elevation, 3DEP lidar', 'U.S. Geological Survey', 'Public domain', 'https://www.usgs.gov/3d-elevation-program'),
        I('Grand Canyon aerial photography, NAIP 2021 and 2023', 'USDA Farm Production and Conservation', 'Public domain', 'https://planetarycomputer.microsoft.com/dataset/naip'),
        I('Satellite imagery', 'Contains modified Copernicus Sentinel data 2020–2026', 'Copernicus open licence', 'https://sentinels.copernicus.eu'),
        I('Dubai, Khumbu, Cairo and wide-area elevation, GLO-30', '© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA', 'Copernicus DEM licence', 'https://registry.opendata.aws/copernicus-dem/'),
        I('Built-up areas beyond the mapped houses, Dubai and Cairo', '© ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium', 'CC BY 4.0, modified', 'https://esa-worldcover.org'),
        I('Loading-screen contours', 'Terrain Tiles, Mapzen and AWS Open Data', 'Attribution', 'https://github.com/tilezen/joerd/blob/master/docs/attribution.md', '3DEP, SRTM and GMTED2010 courtesy of the U.S. Geological Survey. EU-DEM produced using Copernicus data funded by the European Union'),
    ]),
    ('Aircraft and people', [
        I('AS350 body sections', 'Archeopteryxfr, AS350 B2', 'CC BY 4.0, modified', 'https://sketchfab.com/3d-models/76cf31c232bf4514ab1794d28a2b0ee1'),
        I('Cessna 208 body sections', 'helijah, CaravanW', 'CC BY 4.0, modified', 'https://sketchfab.com/3d-models/95BtWuUjjEe0L1C0AVSGfUgBSbP'),
        I('Twin Otter proportions', 'US Army, FM 44-80', 'Public domain', 'https://commons.wikimedia.org/wiki/File:De_Havilland_Canada_UV-18A_Twin_Otter_3-view_line_drawing.png'),
        I('C-130 proportions', 'U.S. Air Force', 'Public domain', 'https://commons.wikimedia.org/wiki/File:Lockheed_C-130_Hercules_3-view.png'),
        I('Human base meshes, skins, hair, clothes', 'MakeHuman team, Joel Palmius, Data Collection AB, Jonas Hauquier', 'CC0', 'https://static.makehumancommunity.org'),
    ]),
    ('Materials and type', [
        I('Ground, bark and leaf photo textures', 'Poly Haven', 'CC0', 'https://polyhaven.com'),
        I('Jost', 'Owen Earl, indestructible type', 'SIL OFL 1.1', 'https://github.com/indestructible-type/Jost'), I('B612', 'The B612 Project Authors, for Airbus', 'SIL OFL 1.1', 'https://github.com/polarsys/b612'),
    ]),
]
def table(name):
    """rows of a licence table as (file, title, author, url, licence)"""
    for line in open(os.path.join(ROOT, 'docs/research/licenses', name)):
        c = [x.strip().strip('`') for x in line.strip().strip('|').split('|')]
        if len(c) < 5 or c[0] in ('file', '') or set(c[0]) <= set('-: '): continue
        m = re.search(r'https?://\S+?(?=[)\s>]|$)', c[3]); yield c[0], c[1], c[2], m.group(0) if m else None, re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', c[4]).replace(', checked live 22 December 2026', '')
def unique(rows):
    seen = set(); out = []
    for r in rows:
        if 'this project' in r[2].lower() or (r[1], r[2]) in seen: continue
        seen.add((r[1], r[2])); out.append(r)
    return out
# every CC-licensed 3D model that ships, straight from the tables; all of them were changed (converted, simplified, recoloured)
models = [I(t, re.sub(r'\s*\(.*', '', a), l + ', modified', u, 'Our changed version is offered under the same licence' if 'SA' in l else None) for f, t, a, u, l in unique([*table('life.md'), *table('city.md')]) if u and 'sketchfab' in u and l.startswith('CC BY')]
sections.insert(2, ('Boats, vehicles, animals, monuments', models))
audio = [I(t, a, l, u, 'Our changed version is offered under the same licence' if 'SA' in l else None) for f, t, a, u, l in unique(table('audio.md'))]
sections.insert(3, ('Music, sound and voice', audio))
n = sum(1 for f in ('life.md', 'city.md', 'audio.md') for r in table(f) if 'NC' in r[4] or 'ND' in r[4]); assert not n, 'a file under a non-commercial or no-derivatives licence is listed as shipped'
MAP = f'{SEN}, Copernicus DEM · Map data {OSM}'
json.dump(dict(version=1, mapAttribution=dict(palm=MAP, alps='Imagery, terrain and buildings © swisstopo', canyon=f'USGS 3DEP, USDA NAIP, Copernicus Sentinel · Map data {OSM}', everest=MAP, giza=MAP),
               sections=[dict(title=t, items=i) for t, i in sections]), open(os.path.join(ROOT, 'public/assets/credits.json'), 'w'), indent=1, ensure_ascii=False)
print('sections:', {t: len(i) for t, i in sections})
