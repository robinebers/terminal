# 3D asset scouting

All from Objaverse 1.0 (Sketchfab uploads, licence field checked, CC-BY 4.0 unless noted). `assets_src/models/<slug>/model.glb` + `meta.json`
(author, URL, licence). Previews in `docs/research/previews/<slug>.jpg`. Scales are arbitrary in most files: rescale to real dimensions.

| slug | what | tris | textures | verdict |
|---|---|---|---|---|
| as350_arch | AS350 B2, red/white, rotor separate | 5.7k | 2K | correct shape, needs a cabin interior, smoother surfaces, better paint |
| caravan_helijah | Cessna 208 amphibian, some interior | 85k | yes | good shape; delete the floats, add fixed gear + cargo pod or belly |
| twinotter_dd | DHC-6 Twin Otter, wheels | 142k | none | accurate shape, needs materials, interior, door |
| jumpsuit_lovric | fitted technical suit (female) | 12k | 2K | fabric/seam reference or base |
| wingsuit | fitted two-tone suit | 156k | 2K | decent body-suit base |
| mtbhelmet | full-face helmet | 112k | 2K | reference only, wrong type for skydiving |
| parachute_nik | 9-cell ram-air canopy with lines | 22k | none | shape reference |
| burjkhalifa_3duae | Burj Khalifa | 662k | none | good silhouette, needs decimation |
| burjalarab_md48 | Burj Al Arab | 49k | none | usable base, remove the base plate and second building |
| datepalm / spruce_evolveduk | trees with leaf cards | 10k / 5k | 1K | good hero trees |
| yacht_sergeif / yacht_small | 35 m motor yacht / sport cruiser | 8.5k / 131k | 4K / 1K | good |
| windsock / chalet | props | 85k / 2k | 2K / 1K | good, decimate the windsock |
| speedboat_patrol | RIB | 96k | none | ok |
| jetski | has a real brand logo | 20k | 4K | repaint before use |

More: an index of 7,450 candidate models (by / by-sa / cc0 / nc flagged) is in `.cache/objaverse/hits/*.json` (uid, name, tags, licence, author, faces,
textures, likes). Only use `by`, `by-sa`, `cc0`. Download: `<root>/tools/py.sh <root>/tools/objaverse/dl.py <root> slug=uid …`.
Preview: `tools/lock.sh gpu -- /opt/homebrew/bin/blender -b --python tools/objaverse/prev.py -- in.glb out.jpg 2>&1 | grep INFO.*dims`.
Other open sources: Poly Haven API and ambientCG (CC0 textures, rocks, plants), MPFB/MakeHuman (CC0 human base mesh + rig), FlightGear hangar (GPL).
