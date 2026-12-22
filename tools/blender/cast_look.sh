#!/bin/bash
# cast_look.sh <blend> <sheet height> <view,view;view,view> [objects] -> /tmp/cast_ref/s1.jpg s2.jpg …  (one sheet per ;-group)
R="$(cd "$(dirname "$0")/../.." && pwd)"; mkdir -p /tmp/cast_ref; n=0
IFS=';' read -ra G <<< "$3"
for g in "${G[@]}"; do n=$((n+1)); [ -n "$NORENDER" ] || CAST_GPU=1 "$R/tools/lock.sh" gpu -- "$R/tools/blender/cast.sh" cast_view.py "$1" "${PFX:-$1}" "$g" "${4:--}" $5 2>&1 | grep -E "Error|error:|line [0-9]"
 f=(); IFS=',' read -ra v <<< "$g"; for x in "${v[@]}"; do f+=("$R/.cache/cast/out/${PFX:-$1}_$x.jpg"); done
 "$R/tools/py.sh" -I "$R/tools/blender/cast_sheet.py" /tmp/cast_ref/${SHEET:-s}$n.jpg "$2" "${f[@]}"; done
