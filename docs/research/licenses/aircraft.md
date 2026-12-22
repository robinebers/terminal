# Aircraft module: assets and licences

| file | title | author | source URL | licence | use |
|---|---|---|---|---|---|
| tools/blender/aircraft_sections_caravan.npz → public/assets/aircraft/caravan*.glb | CaravanW.zip (Cessna 208, wheeled) | helijah | https://sketchfab.com/3d-models/95BtWuUjjEe0L1C0AVSGfUgBSbP | CC-BY 4.0 | fuselage cross-sections, wing and tail planform measured from it; all shipped geometry and textures are new |
| tools/blender/aircraft_sections_as350.npz → public/assets/aircraft/as350*.glb, b3everest*.glb | AS350 B2 | Archeopteryxfr | https://sketchfab.com/3d-models/76cf31c232bf4514ab1794d28a2b0ee1 | CC-BY 4.0 | fuselage cross-sections, fin and stabiliser planform measured from it; all shipped geometry and textures are new |
| public/assets/aircraft/twinotter*.glb | De Havilland Canada UV-18A Twin Otter 3-view line drawing | US Army, FM 44-80 Visual Aircraft Recognition, chapter 9 | https://commons.wikimedia.org/wiki/File:De_Havilland_Canada_UV-18A_Twin_Otter_3-view_line_drawing.png | public domain | dimensions only |
| public/assets/aircraft/c130*.glb | Lockheed C-130 Hercules 3-view | US Air Force (Robins AFB) | https://commons.wikimedia.org/wiki/File:Lockheed_C-130_Hercules_3-view.png | public domain | dimensions only; all geometry and textures are new |

Credit line for the credits screen: "Aircraft shapes based on *CaravanW* by helijah and *AS350 B2* by Archeopteryxfr (Sketchfab, CC BY 4.0), modified."

Everything else (geometry in `tools/blender/aircraft*.py`, all textures, instruments, placards, liveries and registrations) is original work made
for this project. Registrations and operator names are invented. Lettering is rendered with the system font DIN Condensed Bold; no font file ships.

Looked at but not used in any shipped file: `twinotter_dd` (DutchDemon12, CC-BY, too coarse), `caravan_helijah` (helijah, CC-BY, floatplane version).
Reference photos from Wikimedia Commons were only viewed for comparison and are not part of the project.
For the C-130 hold: US Department of Defense photos (public domain) from the Commons category "Lockheed C-130 Hercules interiors", viewed only.
