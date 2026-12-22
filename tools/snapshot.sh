#!/bin/bash
# Local safety copy of the source (no data packs, no dependencies): /tmp/sky_backups/<time>. Keeps the last 12.
R="$(cd "$(dirname "$0")/.." && pwd)"; T=/tmp/sky_backups/$(date +%m%d_%H%M); mkdir -p "$T"
rsync -a --exclude node_modules --exclude .cache --exclude assets_src --exclude dist --exclude shots --exclude public/data "$R/" "$T/"; ls -dt /tmp/sky_backups/*/ | tail -n +13 | xargs rm -rf; du -sh "$T" | cut -f1
