#!/bin/bash
# tools/strip.sh <site> [from] [to] [step] [out.jpg]: the opening as a film strip, one small frame every `step` seconds. Finds cameras inside geometry, bad cuts, missing people.
cd "$(dirname "$0")/.."; S=$1; A=${2:--29.8}; B=${3:-4}; D=${4:-0.75}; O=${5:-shots/tour/strip_$S.jpg}; T=shots/tour/.s$S; rm -rf "$T"; mkdir -p "$T" "$(dirname "$O")"
L=$(/usr/bin/awk -v a=$A -v b=$B -v d=$D 'BEGIN{for(t=a;t<=b+1e-6;t+=d)printf "%.2f ",t}'); V=""; for t in $L; do V="$V__dev.goto({t:$t});"; done; V=""; for t in $L; do V="${V}__dev.goto({t:$t});"; done
node tools/shot.mjs game --q "site=$S" --frames ${FRAMES:-5} --size ${SIZE:-640x360} --timeout 110 --out "$T/v.png" --views "${V%;}" 2>&1 | grep -E "EXC|rror" | cut -c1-300 | head -5
N=$(echo $L | wc -w); i=0; F=""; for t in $L; do mv "$T/v_$i.png" "$T/t$t.png" 2>/dev/null; F="$F $T/t$t.png"; i=$((i+1)); done
CELL=${CELL:-320} tools/py.sh tools/sheet.py "$O" ${COLS:-6} $F; rm -rf "$T"; echo "$O ($N frames)"
