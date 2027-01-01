#!/bin/bash
#SBATCH --account=rrg-izmaylov
#SBATCH --job-name=VO_h2o2_thrsh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=12:00:00
#SBATCH --array=0-9
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err

# Measurement and circuit benchmark for the H2O2 delta_ext sweep produced by
# runs/run_h2o2_thrsh_sweep.sh.  One task per (threshold, sector):
#
#   task = 2 * i_ratio + i_sector      i_sector 0 = A:3, 1 = B:2
#
#   ratio     0.1  1    10   100  1000
#   delta_ext 1e-8 1e-7 1e-6 1e-5 1e-4
#   tasks     0-1  2-3  4-5  6-7  8-9
#
# Writes, beside the dumps of that threshold,
#   QSENSE_ES_dump/h2o2_thrsh_sweep/dext_<delta_ext>/h2o2_VO_<irrep><n>_<r>.json
# with eps^2 M, CNOT/depth (all elements and quantum-only) and the number of
# matrix elements requiring shots.
#
# WALLTIME.  The off-diagonal phase scales as N^2 / 2 with N = n_ucsf.  The
# production 3.0 A sectors (N = 1688 and 1560) ran inside the 6 h of
# run_measurement_benchmark_production.sh.  Tighter delta_ext gives larger N,
# so 12 h is a margin, not a measurement.  Check the first task before
# submitting the rest.
#
# OMP_NUM_THREADS=1 is required: the benchmark forks NPARAL workers.

set -euo pipefail

module load python/3.11

# sbatch runs a COPY of this script from the spool directory, so locate the
# repo from the submission directory (submit from the repo root) or $REPO.
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
MEASDIR="${MEASDIR:-$REPO/measurement}"
# Same WORKDIR as the sweep run (where qsense_subspace.py lives); its dumps land
# in $WORKDIR/QSENSE_ES_dump/h2o2_thrsh_sweep.
WORKDIR="${WORKDIR:-$REPO/qsense}"
SWEEPROOT="${SWEEPROOT:-$WORKDIR/QSENSE_ES_dump/h2o2_thrsh_sweep}"

if [ ! -f "$MEASDIR/Measurement_Benchmarking_Circuit_parallel.py" ]; then
    echo "ERROR: benchmark script not found in $MEASDIR" >&2
    exit 1
fi

VENV="${MEAS_VENV:-}"
if [ -z "$VENV" ]; then
    for cand in "$SCRATCH/seniority_env_tri" "$SCRATCH/qsense_env_tri" \
                "$PROJECT/qsense_env_tri" "$HOME/qsense_env_tri"; do
        if [ -f "$cand/bin/activate" ]; then VENV="$cand"; break; fi
    done
fi
if [ -z "$VENV" ]; then
    echo "ERROR: no venv found; set MEAS_VENV=/path/to/env" >&2
    exit 1
fi
echo "venv: $VENV"
source "$VENV/bin/activate"

cd "$MEASDIR"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
# see run_measurement_benchmark_production.sh: keep MPI on shared memory
export OMPI_MCA_plm=isolated
export OMPI_MCA_ess_singleton_isolated=1
export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=self,vader
export OMPI_MCA_btl_openib_allow_ib=0
export UCX_TLS=self,sm

NCORE="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-192}}"

rdist="${RDIST:-3.0}"
Ethrsh_select_ia=1e-7
read -r -a ratio_grid <<< "${RATIO_GRID:-0.1 1 10 100 1000}"
sectors=("3 A" "2 B")

i_ratio=$(( SLURM_ARRAY_TASK_ID / 2 ))
i_sector=$(( SLURM_ARRAY_TASK_ID % 2 ))
if [ "$i_ratio" -ge "${#ratio_grid[@]}" ]; then
    echo "ERROR: task ${SLURM_ARRAY_TASK_ID} is beyond the grid" >&2
    exit 1
fi
ratio=${ratio_grid[$i_ratio]}
read -r no_states irrep <<< "${sectors[$i_sector]}"

# qsense_subspace.py writes ratio with str(float(...)), e.g. 0.1, 1.0, 1000.0
ratio_tag=$(python3 -c "print(str(float('${ratio}')))")
dext=$(python3 -c "print(f'{${ratio}*${Ethrsh_select_ia}:.0e}')")
dir="$SWEEPROOT/dext_${dext}"

dump="$dir/h2o2_sto3g_12o18e_UCSF_${no_states}_${irrep}_${ratio_tag}_S0_T1e-06_C3_for_Arjun_${rdist}.dump"
outjson="$dir/h2o2_VO_${irrep}${no_states}_${rdist}.json"

echo "task ${SLURM_ARRAY_TASK_ID}: delta_ext ${dext}  ${irrep} n=${no_states}  rOO ${rdist}"
echo "  dump:   ${dump}"
echo "  output: ${outjson}"

if [ ! -f "$dump" ]; then
    echo "ERROR: dump not found: $dump" >&2
    exit 1
fi

python Measurement_Benchmarking_Circuit_parallel.py "$dump" \
    --molecule h2o2 \
    --bond-length "$rdist" \
    --no-states "$no_states" \
    --nparal "$NCORE" \
    --output-json "$outjson"
