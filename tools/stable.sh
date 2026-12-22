#!/bin/bash
# A copy of the project that other people's half-finished edits cannot break: /tmp/sky_stable.
#   tools/stable.sh init            last snapshot of everything + shared data, caches, dependencies
#   tools/stable.sh mine            bring over engine, app, cine, dev, sites, sim, ui, terrain, falls, tools
#   tools/stable.sh take <module>   accept the current state of one module (cast, aircraft, clouds, vegetation, life, city, canopy, audio)
R="$(cd "$(dirname "$0")/.." && pwd)"; D=/tmp/sky_stable
mine() { for m in engine app cine dev sites sim ui render/terrain render/falls; do mkdir -p "$D/src/$m"; rsync -a --delete "$R/src/$m/" "$D/src/$m/"; done; cp "$R/src/main.ts" "$D/src/"; cp "$R"/{index.html,package.json,tsconfig.json,vite.config.ts} "$D/"; rsync -a "$R/tools/" "$D/tools/"; rsync -a "$R/docs/" "$D/docs/"; rsync -a "$R/public/assets/"{ui,engine,ground,credits.json} "$D/public/assets/"; }
case $1 in
  init) S=$(ls -d /tmp/sky_backups/*/ | tail -1); rm -rf "$D"; mkdir -p "$D"; rsync -a "$S" "$D/"; ln -sfn "$R/node_modules" "$D/node_modules"; ln -sfn "$R/.cache" "$D/.cache"; rm -rf "$D/public/data"; ln -sfn "$R/public/data" "$D/public/data"; mine; echo "from $S";;
  mine) mine;;
  take) for m in "${@:2}"; do [ -d "$R/src/render/$m" ] && rsync -a --delete "$R/src/render/$m/" "$D/src/render/$m/"; [ -d "$R/src/$m" ] && rsync -a --delete "$R/src/$m/" "$D/src/$m/"; [ -d "$R/public/assets/$m" ] && rsync -a --delete "$R/public/assets/$m/" "$D/public/assets/$m/"; echo "took $m"; done;;
esac
cd "$D" && npx tsc --noEmit 2>&1 | grep -E "^src/" | cut -c1-160 | head -5; echo "stable ready"
