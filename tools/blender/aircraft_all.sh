#!/bin/bash
# Full rebuild of the aircraft assets. Order: section tables (only after changing a source model) -> tiles -> paint -> Blender build -> merge anchors.
N="nice -n 10 tools/lock.sh cpu:2 --"; set -e; cd "$(dirname "$0")/../.."; PY=tools/py.sh; BL=/opt/homebrew/bin/blender
$N $PY tools/blender/aircraft_tiles.py common twinotter caravan as350 b3everest c130
for k in ${@:-twinotter caravan as350 b3everest c130}; do $N $PY tools/blender/aircraft_paint.py $k; $N $BL -b --factory-startup --python tools/blender/aircraft.py -- $k; done
$PY tools/blender/aircraft_anchors.py
