#!/bin/bash
# tools/release.sh [--keep]   Everything between the source tree and a folder that may go online: type check, build, lossless recompression, checks,
# measured downloads, pruning, versioned layout. Stops at the first problem. The result is ./dist.
set -euo pipefail; cd "$(dirname "$0")/.."; PY=tools/py.sh
mkdir /tmp/sky_release_lock 2>/dev/null || { echo "another release run is active (or remove /tmp/sky_release_lock)"; exit 1; }; trap 'rmdir /tmp/sky_release_lock' EXIT
npx tsc --noEmit | grep -E "^src/(main|app|cine|engine|render|sim|sites|ui|audio)" && { echo "type errors"; exit 1; } || true
python3 tools/lint_comments.py; $PY tools/credits.py; rm -rf dist; npx vite build 2>&1 | grep -E "built in|rror" ; find dist -name '*.tmp' -delete
step() { echo "-- $*"; "$@" || { echo "FAILED ($?): $*"; exit 1; }; }
step $PY -u tools/publish.py dist; step node tools/measure.mjs dist --prune 1; step $PY -u tools/publish.py dist --layout; du -sh dist
