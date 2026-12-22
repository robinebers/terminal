#!/bin/bash
# tools/blender/cast.sh <script.py> [args]  -- Blender with the project-local profile that contains MPFB.
R="$(cd "$(dirname "$0")/../.." && pwd)"
export BLENDER_USER_RESOURCES="$R/.cache/cast/blender_user"
s="$1"; shift
PRE="nice -n 10 $R/tools/lock.sh cpu:2 --"; [ -n "$CAST_GPU" ] && PRE="nice -n 10"   # renders already hold the GPU lock
$PRE /opt/homebrew/bin/blender -b --python-exit-code 1 --python "$R/tools/blender/$s" -- "$@" 2>&1 | grep -vE '^\[(INFO|DEBUG)|^Fra:|^Saved|^ Time|^$|Read blend|^Info'
exit ${PIPESTATUS[0]}
