#!/bin/bash
# Run one tensor_green case and keep everything needed for analysis.
#
#   run_case.sh <problem> <mode> [tolerance] [extra lua]
#
#   problem    hohlraum | crooked_pipe_mg | lattice | vacuum_source (an input in ../inputs)
#   mode       dense    allium's dense Sn sweep
#              tt       tensor sweep, lean (psi never stored densely)
#              cmp      tensor sweep that also sweeps densely every time and
#                       logs the tensor vs dense error of every sweep (stores psi)
#   tolerance  tensor_sweep.cross_tolerance (default 1e-6), ignored for dense
#   extra lua  appended to the -l commands, e.g. "driver.final_time = 1e-9"
#
# Environment:
#   TENSOR_GREEN  path to the tensor_green binary (default: tensor/tensor_green in the
#                 allium build directory ALLIUM_BUILD, default <allium>/build)
#   LAUNCH        MPI launcher (default "mpirun -np ${NP:-1}"), e.g. "srun -n 4",
#                 or LAUNCH="" to run the binary directly
#   RUNS          parent directory of the run directories (default ./runs)
#   NAME          run directory name (default <problem>_<mode>[_<tolerance>])
#   ARGS          extra tensor_green arguments, e.g. "-mc 10" or "-sr 1"
#   PARAVIEW      1 to also write ParaView output at the write times (tens of MB
#                 per write); by default only the diagnostics CSV files are written
#   OMP_NUM_THREADS, HOHLRAUM_GROUPS, CP_GROUPS, LATTICE_GROUPS are passed through.
#
# Writes <RUNS>/<NAME>/{cmd.txt, log.yaml, time.txt, out/...}; out/diagnostics
# holds steps.csv, sweeps.csv and fields_<n>.csv (see tensor_green.cpp).
# no core dumps (multi GB per crashing rank)
ulimit -c 0
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ALLIUM_ROOT=$(cd "$HERE/../.." && pwd)
TG=${TENSOR_GREEN:-${ALLIUM_BUILD:-$ALLIUM_ROOT/build}/tensor/tensor_green}
LAUNCH=${LAUNCH-mpirun -np ${NP:-1}}

PROBLEM=$1
MODE=$2
TOL=${3:-1e-6}
EXTRA=${4:-}

case $MODE in
	dense) TS=""; SUFFIX="" ;;
	tt) TS="driver.tensor_sweep = {cross_tolerance = $TOL, contract = true}"; SUFFIX="_$TOL" ;;
	cmp) TS="driver.tensor_sweep = {cross_tolerance = $TOL, contract = true, compare = true}"; SUFFIX="_$TOL" ;;
	*) echo "unknown mode $MODE" >&2; exit 1 ;;
esac

NAME=${NAME:-${PROBLEM}_${MODE}${SUFFIX}}
DIR=$(mkdir -p "${RUNS:-$PWD/runs}/$NAME" && cd "${RUNS:-$PWD/runs}/$NAME" && pwd)
rm -rf "$DIR/out"

VIZ=""
[ "${PARAVIEW:-0}" = 1 ] || VIZ="if output.visualization then output.visualization.type = {} end"
LUA="output.root = \"$DIR/out\"; output.restart = nil; $VIZ; $TS; $EXTRA"
CMD=($LAUNCH "$TG" -i "$HERE/../inputs/$PROBLEM.lua" ${ARGS:-} -l "$LUA")

{
	echo "date: $(date)"
	echo "host: $(hostname)"
	echo "command: ${CMD[*]}"
	env | grep -E '^(OMP_|HOHLRAUM_GROUPS|CP_GROUPS|LATTICE_GROUPS|PARAVIEW|SLURM_JOB_ID|SLURM_CPUS)' || true
} > "$DIR/cmd.txt"

# GNU time reports the maximum resident set size of the launched processes;
# tensor_green itself records the per step peak of every rank in steps.csv
if [ -x /usr/bin/time ] && /usr/bin/time -v true 2>/dev/null; then
	/usr/bin/time -v -o "$DIR/time.txt" "${CMD[@]}" > "$DIR/log.yaml" 2>&1
else
	"${CMD[@]}" > "$DIR/log.yaml" 2>&1
fi
echo "$NAME done: $DIR"
