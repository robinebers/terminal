#!/bin/bash
# Re-captures the title/briefing backdrops from the engine: public/assets/ui/hero/<site>.jpg. Run after the world changes.
cd "$(dirname "$0")/.."; T=$(mktemp -d)
one() { node tools/shot.mjs world --q "site=$1&scale=1" --frames 70 --size 2560x1440 --timeout 70 --out "$T/$1.png" --eval "__dev.e.quality.clouds=3;__dev.e.quality.vegetation=3;0" --views "$2" 2>&1 | grep -iE "ERROR|EXC"; }
want="${1:-palm alps canyon everest}"
for s in $want; do case $s in
  palm) one palm "__dev.cam({x:-600,z:2300,y:640,h:334,p:-9,fov:55})";;
  alps) one alps "__dev.cam({x:-60,z:-1700,alt:430,h:166,p:-3,fov:58})";;
  canyon) one canyon "__dev.cam({x:-3400,z:500,alt:1250,h:72,p:-11,fov:52})";;
  everest) one everest "__dev.cam({x:-900,z:1500,y:5900,h:33,p:-5,fov:42})";;
esac; done
tools/py.sh - "$T" $want <<'PY'
import sys
from PIL import Image
for s in sys.argv[2:]: Image.open(f'{sys.argv[1]}/{s}_0.png').convert('RGB').save(f'public/assets/ui/hero/{s}.jpg', quality=86, optimize=True, progressive=True)
PY
ls -la public/assets/ui/hero | awk 'NR>3{print $5,$9}'; rm -rf "$T"
