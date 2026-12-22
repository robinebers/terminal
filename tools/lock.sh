#!/bin/bash
# tools/lock.sh <name>[:slots] -- <command...>   Serialises heavy work between agents. Stale locks (dead pid) are taken over.
#   gpu     one at a time (tools/shot.mjs, film.mjs and play.mjs take it by themselves)
#   cpu:2   Blender, heavy Python, video encodes: at most two of them on the whole machine
spec="$1"; shift; [ "$1" = "--" ] && shift
name="${spec%%:*}"; n=1; [ "$spec" != "$name" ] && n="${spec##*:}"
if [ "$n" = 1 ]; then S=("/tmp/sky_lock_${name}"); else S=(); for i in $(seq 1 "$n"); do S+=("/tmp/sky_lock_${name}_$i"); done; fi
while :; do
  for L in "${S[@]}"; do
    if mkdir "$L" 2>/dev/null; then echo $$ > "$L/pid"; trap 'rm -rf "$L"' EXIT INT TERM; "$@"; exit $?; fi
    p=$(cat "$L/pid" 2>/dev/null); if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null; then rm -rf "$L"; fi
  done
  sleep 0.5
done
