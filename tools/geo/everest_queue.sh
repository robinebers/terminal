#!/bin/zsh
# Full Everest bake, one job at a time. Needs the downloads of everest_src.py (dem 0-10, s2 4-10, nir 4-10) and canyon_osm.py everest 0.13 0.15.
echo "superseded: this writes first-generation heights, see docs/research/geo_canyon_everest.md"; exit 1
cd ${0:A:h}/../..; P=(nice -n 10 tools/py.sh -W ignore); B=tools/geo/everest_bake.py
$P tools/geo/everest_height.py
$P $B match
for l in 4 5 6 7 8 10 9; do until [ -f .cache/geo_everest/s2_$(printf %02d $l)_4096.npy -a -f .cache/geo_everest/nir_$(printf %02d $l)_2048.npy ]; do sleep 5; done; $P tools/geo/everest_color.py $l; done
$P $B match; $P $B aux 0 1 2 3 4 5 6 7 8 9 10; $P $B vectors; $P $B trees; $P $B fallback; $P $B match; $P $B pack
$P tools/geo/canyon_check.py numbers everest; $P tools/geo/canyon_check.py sheet everest
