#!/bin/bash
# tools/film.sh <site> <t0> <secs> <out.mp4> [view] : records the running game from mission time t0
cd "$(dirname "$0")/.." && node tools/shot.mjs game --q "site=$1&t=$2&view=${5:-chase}" --size ${SIZE:-1280x720} --video "$4" --secs "$3" --fps 30 --timeout 560 2>&1 | grep -vE "^·" | tail -3
