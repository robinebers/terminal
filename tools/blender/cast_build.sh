#!/bin/bash
# Rebuild the cast from the simulated suits: gear -> head -> GLB, for m, f and their cold-weather versions.
# Full pipeline (slow steps first): cast_human.py b, cast_body.py b, cast_extras.py b, cast_suit.py b [rest|puffy], then this, cast_bakeio.py b [puffy], cast_tex.py, cast_tex2.py
cd "$(dirname "$0")"; B=./cast.sh
for b in ${*:-m f}; do $B cast_gear.py $b >/tmp/cb1_$b.txt 2>&1 && $B cast_head.py $b >/tmp/cb2_$b.txt 2>&1 && $B cast_export.py $b >/tmp/cb3_$b.txt 2>&1; $B cast_gear.py $b puffy >/tmp/cb4_$b.txt 2>&1 && $B cast_export.py $b puffy >/tmp/cb5_$b.txt 2>&1; grep -hE "GLB|LOD|Error" /tmp/cb[1-5]_$b.txt; done
