#!/bin/bash
# Run an OSIRIS input deck in its own output directory.
#
#   ./run_osiris.sh input_decks/smoke_test.2d          # new run in runs/smoke_test/
#   ./run_osiris.sh -b input_decks/perp_inplane.2d     # same, in the background (nohup)
#   ./run_osiris.sh -r input_decks/perp_inplane.2d     # restart runs/perp_inplane/ from its restart files
#
# The number of MPI ranks is read from node_number in the deck, so it always
# matches the domain decomposition. The dimension is read from the file
# extension (.1d / .2d / .3d).
#
# Environment variables:
#   OSIRIS_BIN   directory containing osiris-1D.e / osiris-2D.e  (default: ~/osiris/bin)
#   RUNS_DIR     where run directories are created                (default: ./runs)
#   MPIRUN       MPI launcher command                             (default: mpirun)

set -euo pipefail

OSIRIS_BIN="${OSIRIS_BIN:-$HOME/osiris/bin}"
RUNS_DIR="${RUNS_DIR:-$(pwd)/runs}"
MPIRUN="${MPIRUN:-mpirun}"

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

restart=false
background=false
while getopts 'rbh' flag; do
    case "$flag" in
        r) restart=true ;;
        b) background=true ;;
        *) usage ;;
    esac
done
shift $((OPTIND - 1))
[ $# -eq 1 ] || usage

deck="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
[ -f "$deck" ] || { echo "No such deck: $1"; exit 1; }

name="$(basename "$deck")"
name="${name%.*}"
dim="${deck##*.}"; dim="${dim%d}"
exe="$OSIRIS_BIN/osiris-${dim}D.e"
[ -x "$exe" ] || { echo "OSIRIS executable not found: $exe (set OSIRIS_BIN)"; exit 1; }

# Total MPI ranks = product of the node_number entries in the deck.
nodes=$(grep -E '^[[:space:]]*node_number' "$deck" | head -1 | sed 's/.*=//; s/,/ /g' \
        | awk '{p=1; for(i=1;i<=NF;i++) p*=$i; print p}')

run_dir="$RUNS_DIR/$name"
if $restart; then
    [ -d "$run_dir/RE" ] || { echo "No restart files in $run_dir/RE"; exit 1; }
    args=(-r input_file.txt)
    log=osiris_restart.log
else
    if [ -e "$run_dir" ]; then
        echo "$run_dir already exists. Remove it or rename the deck first."
        exit 1
    fi
    mkdir -p "$run_dir"
    cp "$deck" "$run_dir/input_file.txt"
    args=(input_file.txt)
    log=osiris.log
fi

cd "$run_dir"
echo "Running $name: $nodes MPI ranks, ${dim}D, output in $run_dir"
if $background; then
    nohup "$MPIRUN" -n "$nodes" "$exe" "${args[@]}" > "$log" 2>&1 &
    echo "Started in background (PID $!). Follow with: tail -f $run_dir/$log"
else
    "$MPIRUN" -n "$nodes" "$exe" "${args[@]}" 2>&1 | tee "$log"
fi
