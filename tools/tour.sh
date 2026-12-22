#!/bin/bash
# tools/tour.sh <site> [out.jpg]: the same 16 beats of a jump every time, as one contact sheet. The quickest way to spot a regression.
cd "$(dirname "$0")/.."; S=$1; O=${2:-shots/tour/$S.jpg}; T=shots/tour/.$S; rm -rf "$T"; mkdir -p "$T" "$(dirname "$O")"
V="__dev.goto({t:-27.5});__dev.goto({t:-22.5});__dev.goto({t:-19});__dev.goto({t:-15.4});__dev.goto({t:-12.5});__dev.goto({t:-9});__dev.goto({t:-5});__dev.goto({t:-1.8});__dev.goto({t:0.8});__dev.goto({t:8,view:'chase'});__dev.goto({t:18,view:'chase'});__dev.goto({t:26,view:'helmet'});__dev.goto({phase:'deploy',agl:1190,view:'chase',skip:1.4});__dev.goto({phase:'canopy',agl:700,view:'chase',skip:4});__dev.goto({phase:'canopy',agl:160,view:'chase',skip:4});__dev.goto({phase:'canopy',agl:12,view:'chase',skip:9})"
node tools/shot.mjs game --q "site=$S" --frames ${FRAMES:-10} --size 1280x720 --timeout 100 --out "$T/v.png" --views "$V" 2>&1 | grep -E "ERR|EXC|error" | cut -c1-300 | head -5
CELL=480 tools/py.sh tools/sheet.py "$O" 4 $(for i in $(seq 0 15); do echo "$T/v_$i.png"; done); rm -rf "$T"; echo "$O"
