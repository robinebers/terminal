#!/bin/sh
# throttled runner on the shared machine: one heavy job at a time
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
exec ../lock.sh alps -- nice -n 10 ../py.sh "$@"
