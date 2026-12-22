#!/bin/bash
# life.sh <script.py> group [group …]: bake groups in parallel (two at a time, each holding a cpu:2 slot), then merge. Example: life.sh life_cars.py a b c d e
cd "$(dirname "$0")/../.."; S=$1; shift; F='KIT|WROTE|SHOT|Error|error|Traceback|File .*life'
printf '%s\n' "$@" | xargs -P 2 -I{} nice -n 10 tools/lock.sh cpu:2 -- sh -c "/opt/homebrew/bin/blender -b --python-exit-code 1 --python tools/blender/$S -- {} 2>&1 | grep -E '$F' | cut -c1-220"
nice -n 10 tools/lock.sh cpu:2 -- /opt/homebrew/bin/blender -b --python-exit-code 1 --python tools/blender/$S -- merge 2>&1 | grep -E "$F" | cut -c1-220
