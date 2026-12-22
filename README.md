# TERMINAL

![TERMINAL](public/share.jpg)

**[Jump now: skydive-opus.vercel.app](https://skydive-opus.vercel.app)**

A photoreal skydive simulator for the browser. Five real places, each under the real sun of a real moment, from 30 seconds before the exit to the walk back.

| Jump | Where you land | Exit | Aircraft | Moment |
|---|---|---|---|---|
| **The Palm** | Palm Jumeirah drop zone, Dubai | 13,000 ft | Twin Otter | 15 January, 08:10: low sun, glassy sea, tower shadows across the water |
| **The Valley** | Lauterbrunnen, Swiss Alps | 15,100 ft MSL | AS350 helicopter | 4 October, 12:10: the sun has just cleared the east wall and reached the meadow |
| **The Canyon** | Tonto Platform, Grand Canyon | 16,100 ft MSL | Cessna Caravan | 21 August, 17:52: monsoon cumulus, last light on the walls |
| **The Roof** | Syangboche airstrip, below Everest | 23,000 ft MSL | B3 helicopter, on oxygen | 4 November, 07:45: clear post-monsoon morning |
| **The Pyramids** | desert plateau west of Menkaure, Giza | 13,300 ft MSL | C-130, off the ramp | 20 February, 16:45: an hour before sunset, long shadows, dust in the air |

## Run it

```bash
git clone --depth 1 https://github.com/robinebers/terminal.git   # about 700 MB, mostly landscapes
cd terminal
npm install
npm run dev        # http://127.0.0.1:5180
```

Production build: `npm run build`, then `npm run preview` (same address). The `dist` folder is a static site and works from any web server or sub-folder.

You need a browser with **WebGPU** (current Chrome, Edge or Safari). Use headphones. A jump downloads 125 to 145 MB once.

To publish: `tools/release.sh`, then upload `dist` (`tools/deploy.sh` does it for Vercel). It runs the type check, the build, `tools/publish.py` (lossless smaller heights, privacy and licence checks), `tools/measure.mjs` (what each jump downloads, and whether anything is missing or never used) and puts everything into a versioned folder that browsers may keep.

`http://127.0.0.1:5180/?demo=1` lets every jump fly itself, from the door to the target. The briefing has a button for that too.

## Fly it

| | Freefall | Under canopy |
|---|---|---|
| `W` `S` | dive forward, slide back | front risers, brakes |
| `A` `D` | turn | left and right toggle |
| `Q` `E` | side-slide | |
| `Shift` | track | front risers |
| `Space` | **pull** | both toggles: brake and **flare** |
| Mouse | look around | hold the button to fly with the toggles |

`C` camera (chase, helmet, videographer) · `H` instruments · `P` pause · `R` jump again · `M` sound · `F` full screen · `Tab` units. Gamepads and touch work too. The full table is under Settings.

Pull at the marked height, fly a pattern into the wind, and flare when your feet are about a body length and a half above the ground.

## What is real

- **Terrain and imagery**: swisstopo 10 cm photography and 0.5 m elevation in the Alps, USGS lidar and aerial photography in the canyon, Copernicus satellites in Dubai, Nepal and Egypt, refined by erosion modelling and painted from mapped roads, pools, fields and paths, in nested levels from 12 cm to 500 km.
- **Cities and villages** from mapped footprints and heights: 120,000 buildings in Dubai, 37,800 in the Bernese Oberland, Namche Bazaar on its terraces, Cairo behind the pyramids, and the pyramids themselves course by course.
- **Light**: the sun is where it was, physically based sky, aerial perspective and multiple scattering, mountain and cloud shadows, bounced light.
- **Flight**: six degrees of freedom in freefall, density altitude, winds aloft, a ram-air wing with toggles, risers, stall and flare, body swing on opening.

## How it is built

TypeScript and WGSL on raw WebGPU, no runtime libraries.

| Folder | |
|---|---|
| `src/engine` | renderer: atmosphere, shadows, deferred lighting, temporal upscaling, film response, models |
| `src/render` | terrain and sea, city, vegetation, clouds, waterfalls, life, aircraft, people, parachutes |
| `src/sim` | flight physics, jump choreography, companions, autopilot, controls |
| `src/cine` | storyboard, cameras, replay |
| `src/audio`, `src/ui` | score, sound design, voices; interface |
| `src/app`, `src/main.ts` | one jump session; the application |
| `tools` | geodata, Blender and audio pipelines, screenshot and test tools |
| `docs` | contracts, engine guide, data notes, every licence |

Tests: `npm test`, `npm run check`. End to end in headless Chrome: `node tools/play.mjs --site alps --full 1`, against a published site with `--url https://…`. `python tools/live_check.py <url>` compares a published site with the local `dist` file by file.

Everything you see in a jump is rendered live. Behind the loading screen the game times a few frames and picks its resolution; from then on the resolution follows the frame rate (Settings, Quality: Auto). Only the title backdrops (`tools/herofilm.sh`) and the film (`tools/trailer.py`) are recordings, both made with the same engine.

## Raw material

Everything the game needs is in `public`. The raw material is not in this repository: about 18 GB of map data and 4.5 GB of original sounds, 3D models and figures. Only the scripts in `tools/geo`, `tools/audio` and `tools/blender` read it, from `.cache` and `assets_src`, and only to rebuild a landscape, a sound or a model. Every source with its address is listed in `docs/research/licenses`. Expect some handwork if you rebuild from zero.

## Licence and credits

The code and our own assets are under the [MIT licence](LICENSE). **Third-party material in `public` keeps its own licence**, see [THIRD_PARTY.md](THIRD_PARTY.md).

Everything used is listed in the game under Credits, and per file in `docs/research/licenses`. © swisstopo. USGS and USDA (public domain). Contains modified Copernicus Sentinel data. Map data © OpenStreetMap contributors (ODbL): the vector files under `public/data` are derived databases and stay under that licence.

This is a simulator. Parachuting into Grand Canyon National Park is illegal, and nothing here is training for a real jump.
