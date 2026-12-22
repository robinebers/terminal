#!/bin/bash
# Python for the picture, film and release tools. Set up once: python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt
R="$(cd "$(dirname "$0")/.." && pwd)"; p="$R/.venv/bin/python"; [ -x "$p" ] && exec "$p" "$@"; exec python3 "$@"
