#!/bin/sh
# Put all generated data, logs and the compiled library in a fresh directory.
set -eu
if [ "$#" -ne 1 ] || [ -z "$1" ]; then
    echo 'Usage: sh reproduce.sh NEW_DIRECTORY' >&2
    exit 2
fi
case "$1" in
    /*) dest=$1 ;;
    *)  dest=$PWD/$1 ;;
esac
cd "$(dirname "$0")"
mkdir "$dest"
mkdir "$dest/bench" "$dest/cpu" "$dest/data"
cp data/*.npz "$dest/data/"
cp bench/*.py "$dest/bench/"
cp cpu/*.py cpu/kernel.cpp "$dest/cpu/"
cp check.sh check_tables.py "$dest/"
cd "$dest"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -c 'import sys; sys.exit("Disable Python optimization") if not __debug__ else None'
python -B bench/panel.py
python -B bench/replay.py
for seed in 432 433 434; do
    TIMING_SEED=$seed python -B cpu/run.py
done
python -B cpu/summary.py
python -B check_tables.py
printf 'New results saved in %s\n' "$dest"
