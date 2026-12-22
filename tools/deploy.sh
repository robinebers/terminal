#!/bin/bash
# tools/deploy.sh [--prod]   Uploads ./dist (made by tools/release.sh) to Vercel. Team: $VERCEL_SCOPE or the file .vercel-scope; project: $VERCEL_PROJECT.
# Without --prod: a preview with its own address, the public site stays as it is.
set -euo pipefail; cd "$(dirname "$0")/.."
[ -f dist/vercel.json ] && [ -d dist/v ] || { echo "dist is not a finished release: run tools/release.sh first"; exit 1; }
[ ! -e dist/.publishing ] || { echo "dist was left half converted: run tools/release.sh again"; exit 1; }
SCOPE="${VERCEL_SCOPE:-$(cat .vercel-scope 2>/dev/null || true)}"; [ -n "$SCOPE" ] || { echo "set VERCEL_SCOPE to your Vercel team, or write it into .vercel-scope"; exit 1; }
npx --yes vercel@latest deploy dist "$@" --yes --scope "$SCOPE" --project "${VERCEL_PROJECT:-skydive-opus}" 2>&1 | sed -E 's/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+/<mail>/g'
