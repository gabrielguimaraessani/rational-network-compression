#!/bin/sh
set -eu
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != --no-cpu ]; }; then
    echo 'Usage: sh check.sh [--no-cpu]' >&2
    exit 2
fi
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B check_tables.py
python -B bench/replay.py
if [ "$#" -eq 0 ]; then
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    mkdir "$work/cpu" "$work/bench"
    cp cpu/run.py cpu/kernel.cpp "$work/cpu/"
    cp -R data "$work/"
    cp -R bench/models "$work/bench/"
    python -B "$work/cpu/run.py" --verify
fi
