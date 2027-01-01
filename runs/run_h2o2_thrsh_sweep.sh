#!/bin/bash
#SBATCH --account=rrg-izmaylov
#SBATCH --job-name=h2o2_thrsh_sweep
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err

# delta_ext sweep for the H2O2 five-lowest-singlet subspace at ONE geometry.
# Revision memo section 3: "At one fixed peroxide geometry, vary only the
# pair-selection threshold."
#
# WHAT IS VARIED.  The pair-selection threshold of the paper is
#
#       delta_ext = ratio * Ethrsh_select_ia
#
# (qsense_subspace.py: a pair goes to S_ext when |dE| >= ratio*Ethrsh_select_ia,
# and the product cutoff is eps_l = (ratio*Ethrsh_select_ia)**l).  Ethrsh alone
# also enters one other cutoff in the selection (the chain branch,
# Ethrsh**3/100), so Ethrsh is HELD FIXED at the production value 1e-7 and only
# ratio moves.  That way delta_ext is the only quantity that changes.
#
#   task  ratio   delta_ext   note
#   0     0.1     1e-8        production setting (Tables VI-VIII); rerun here
#                             so time and memory are measured the same way
#   1     1       1e-7
#   2     10      1e-6
#   3     100     1e-5
#   4     1000    1e-4
#
# Override with RATIO_GRID="0.1 10 1000" and a matching --array range.
#
# CLASSICAL PAIR-CONFIGURATION ROW (memo section 2, row 2: "Selected CSFs
# plus explicit pair configurations, with all rotation angles zero ... First
# hold the orbitals fixed"):
#
#   sbatch --array=0 --export=ALL,CLASSICAL=1 <this script>
#
# CLASSICAL=1 runs the same selection as the chosen threshold (task 0 is
# delta_ext = 1e-8, the production basis), then holds every angle at zero
# (QSENSE_THETA_ZERO=1, no angle optimization) and the orbitals fixed
# (opt_orb False), and diagonalizes that basis.  Comparing it with the Q-SENSE
# row at the same threshold shows what the rotations add at fixed basis.
# No measurement run is needed: with no rotations there are no circuits.
# Output goes to dext_<delta_ext>_classical/.
#
# WHAT IS HELD FIXED (the production values at 3.0 A):
#   rOO 3.0, singlet, sectors A:3 + B:2 (the five lowest singlets),
#   csf_small_thrsh (delta_CSF) 1e-6, Ethrsh_select_ia 1e-7, l_max 3,
#   Uopt_thrsh 1e-6, active window MOs 2..11, orbital optimization on,
#   ORBOPT_CONV left at its default (1e-4).
#
# Both sectors of one threshold run in the same task, each on half the node.
#
# OUTPUT.  The dump name encodes ratio, so the files would not collide, but
# each threshold still gets its own directory to keep the sweep separate from
# the production dumps:
#
#   QSENSE_ES_dump/h2o2_thrsh_sweep/dext_<delta_ext>/
#       h2o2_sto3g_12o18e_UCSF_<n>_<irrep>_<ratio>_S0_T1e-06_C3_for_Arjun_3.0.{dump,json}
#       run_<irrep>_n<n>.log        full qsense log (candidate counts, [TIMING])
#       time_<irrep>_n<n>.txt       /usr/bin/time -v (wall time, peak memory)
#
# Next steps:
#   sbatch runs/run_meas_h2o2_thrsh_sweep.sh      (shots, CNOTs per threshold)
#   python3 analysis/collect_h2o2_thrsh_sweep.py  (the table)

set -uo pipefail

module load python/3.11

VENV=""
for cand in "$SCRATCH/qsense_env_tri" "$PROJECT/qsense_env_tri" \
            "$HOME/qsense_env_tri"; do
    if [ -f "$cand/bin/activate" ]; then VENV="$cand"; break; fi
done
if [ -z "$VENV" ]; then
    echo "ERROR: qsense_env_tri not found in \$SCRATCH, \$PROJECT, or \$HOME" >&2
    exit 1
fi
echo "venv: $VENV"
source "$VENV/bin/activate"

# sbatch runs a COPY of this script from the spool directory, so locate the
# repo from the submission directory (submit from the repo root) or $REPO.
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
WORKDIR="${WORKDIR:-$REPO/qsense}"
cd "$WORKDIR"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

NCORE="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-192}}"

# --- fixed: production values at rOO = 3.0 A ---
rdist="${RDIST:-3.0}"
s_by2=0
csf_small_thrsh=1e-6
Ethrsh_select_ia=1e-7
combo_order=3
Uopt_thrsh=1e-6
opt_orb="${OPT_ORB:-True}"
suffix=""
if [ "${CLASSICAL:-0}" = "1" ]; then
    opt_orb=False                    # orbitals held fixed
    export QSENSE_THETA_ZERO=1       # angles held at zero, not optimized
    suffix="_classical"
fi
actmo_start=2
actmo_end=11
HAMTAG=h2o2_sto3g_12o18e
read -r -a sectors <<< "${SECTORS:-A:3 B:2}"

# --- varied: ratio, hence delta_ext = ratio * Ethrsh_select_ia ---
read -r -a ratio_grid <<< "${RATIO_GRID:-0.1 1 10 100 1000}"
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#ratio_grid[@]}" ]; then
    echo "ERROR: task ${SLURM_ARRAY_TASK_ID} is beyond the grid" >&2
    exit 1
fi
ratio=${ratio_grid[$SLURM_ARRAY_TASK_ID]}
dext=$(python3 -c "print(f'{${ratio}*${Ethrsh_select_ia}:.0e}')")

export QSENSE_DUMPDIR="QSENSE_ES_dump/h2o2_thrsh_sweep/dext_${dext}${suffix}"
mkdir -p "$WORKDIR/$QSENSE_DUMPDIR"

hamfile="$WORKDIR/Ham_gen/hamiltonians/ES_Hamiltonians/${HAMTAG}_phys_spatial_${rdist}"
if [ ! -f "$hamfile" ]; then
    echo "ERROR: Hamiltonian not found: $hamfile" >&2
    exit 1
fi

# wall time and peak memory per sector
TIMECMD=""
if [ -x /usr/bin/time ]; then TIMECMD="/usr/bin/time -v"; fi

per=$(( NCORE / ${#sectors[@]} ))
[ "$per" -lt 1 ] && per=1

echo "================================================================"
echo "  H2O2 delta_ext sweep -- task ${SLURM_ARRAY_TASK_ID}"
echo "  rOO = ${rdist} A   sectors: ${sectors[*]}"
echo "  delta_ext = ratio x Ethrsh = ${ratio} x ${Ethrsh_select_ia} = ${dext}"
echo "  fixed: delta_CSF ${csf_small_thrsh}  l_max ${combo_order}  Uopt ${Uopt_thrsh}"
echo "  opt_orb ${opt_orb}   angles zero: ${QSENSE_THETA_ZERO:-0}   (CLASSICAL=${CLASSICAL:-0})"
echo "  dumps -> ${QSENSE_DUMPDIR}"
echo "  ${NCORE} cores -> ${#sectors[@]} sectors x ${per} cores"
echo "================================================================"

for spec in "${sectors[@]}"; do
    irrep="${spec%%:*}"
    no_states="${spec##*:}"
    log="$WORKDIR/$QSENSE_DUMPDIR/run_${irrep}_n${no_states}.log"
    tlog="$WORKDIR/$QSENSE_DUMPDIR/time_${irrep}_n${no_states}.txt"
    (
        # arg order: 1 hamfile 2 mp2_thrsh 3 nparal 4 actmo_start 5 actmo_end
        #   6 rdist 7 Ethrsh_select_ia 8 Uopt_thrsh 9 initial_orb_rot 10 opt_orb
        #   11 internal_mo_start 12 internal_mo_end 13 irrep 14 no_states
        #   15 ratio 16 combo_order 17 S_by2 18 csf_small_thrsh
        if [ -n "$TIMECMD" ]; then
            $TIMECMD -o "$tlog" python qsense_subspace.py \
                "$hamfile" 0 "$per" "$actmo_start" "$actmo_end" "$rdist" \
                "$Ethrsh_select_ia" "$Uopt_thrsh" False "$opt_orb" \
                "$actmo_start" "$actmo_end" \
                "$irrep" "$no_states" "$ratio" "$combo_order" "$s_by2" \
                "$csf_small_thrsh"
        else
            t0=$(date +%s)
            python qsense_subspace.py \
                "$hamfile" 0 "$per" "$actmo_start" "$actmo_end" "$rdist" \
                "$Ethrsh_select_ia" "$Uopt_thrsh" False "$opt_orb" \
                "$actmo_start" "$actmo_end" \
                "$irrep" "$no_states" "$ratio" "$combo_order" "$s_by2" \
                "$csf_small_thrsh"
            echo "Elapsed (wall clock) seconds: $(( $(date +%s) - t0 ))" > "$tlog"
        fi
    ) > "$log" 2>&1 &
done

wait
echo "task ${SLURM_ARRAY_TASK_ID} (delta_ext ${dext}) done"
