#!/bin/bash
# life_people.sh [names…]  builds people (two at a time, each holding a cpu:2 slot) with the project-local MPFB profile (read-only use of the cast builder's install), merges, packs textures
R="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$R"; mkdir -p .cache/life; [ -d .cache/life/blender_user ] || cp -R .cache/cast/blender_user .cache/life/blender_user; export BLENDER_USER_RESOURCES="$R/.cache/life/blender_user"; F='KIT|WROTE|Traceback|Error|life_people'
B="/opt/homebrew/bin/blender -b --python-exit-code 1 --python tools/blender/life_people.py --"
[ "$1" = merge ] || printf '%s\n' "$@" | xargs -P 2 -I{} nice -n 10 tools/lock.sh cpu:2 -- sh -c "$B {} 2>&1 | grep -vE '^\[|DEBUG' | grep -E '$F' | cut -c1-260"
nice -n 10 tools/lock.sh cpu:2 -- $B merge 2>&1 | grep -E "$F" | grep -v "KIT people" | cut -c1-260; nice -n 10 tools/lock.sh cpu:2 -- tools/py.sh tools/blender/life_people_tex.py | tail -2
