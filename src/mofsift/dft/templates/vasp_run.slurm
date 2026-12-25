#!/bin/bash
# VASP job of one run folder written by "mofsift dft prepare": {{record}} / {{run}}
# (stages: {{stages}}).
#
# A generic Slurm template. mofsift does not submit it and knows nothing about your cluster.
# Before you submit it BY HAND from this folder:
#   1. replace every value that starts with EDIT_ (time, tasks, how VASP is started);
#   2. build the POTCAR in this folder as POTCAR.spec says, and check it:
#        mofsift dft check-potcar POTCAR --spec POTCAR.spec
#   3. give your account on the command line, so that it is stored nowhere:
#        sbatch --account=YOUR_ACCOUNT run.slurm
#
# The script can be submitted again after the time limit stopped it: the relaxation continues
# from its last CONTCAR, and a stage marked as done (relax/RELAX_DONE, static/STATIC_DONE) is
# not repeated. To accept a relaxation that you stopped by hand, write a file relax/RELAX_DONE
# whose text starts with "stopped" and says why; "mofsift dft parse" reports it as such.
#
#SBATCH --job-name={{job_name}}
#SBATCH --time={{time}}
#SBATCH --nodes={{nodes}}
#SBATCH --ntasks={{ntasks}}
#SBATCH --output=slurm-%j.out
##SBATCH --partition=EDIT_PARTITION
##SBATCH --mem=EDIT_MEMORY

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# How VASP is made available on your cluster (module lines, environment):
{{setup}}
VASP_STD="{{vasp_std}}"       # the standard executable, for example vasp_std
VASP_GAM="{{vasp_gam}}"       # the Gamma-point executable, used for a 1 1 1 mesh; may equal VASP_STD
LAUNCH="{{launcher}}"         # what starts an MPI program, for example srun

MAX_ROUNDS={{max_relax_rounds}}          # restarts of the relaxation within one job
STATIC_GEOMETRY="{{static_geometry}}"    # CONTCAR the static stage starts from; empty = its own POSCAR

if grep -v '^#' "$0" | grep -q 'EDIT''_[A-Z]'; then
  echo "run.slurm still holds EDIT_ values: set them before submitting" >&2; exit 2
fi
[ -s POTCAR ] || { echo "POTCAR is missing: build it as POTCAR.spec says" >&2; exit 2; }

pick_exe() {  # the Gamma-point executable when line 4 of KPOINTS is "1 1 1"
  if [ "$(sed -n 4p KPOINTS | tr -s ' ' | sed 's/^ //;s/ $//')" = "1 1 1" ]; then
    echo "$VASP_GAM"; else echo "$VASP_STD"; fi
}
run_vasp() { $LAUNCH "$(pick_exe)" > "$1" 2>&1; }
has_positions() { [ "$(wc -l < "$1" 2>/dev/null || echo 0)" -gt 8 ]; }
relax_converged() {  # $1 = number of the round
  # VASP reports ionic convergence, and either the round was a restart or it took at most
  # three ionic steps: one converged round from a far start is not trusted.
  grep -q "reached required accuracy" OUTCAR 2>/dev/null || return 1
  [ "$1" -ge 2 ] || [ "$(grep -c 'F=' OSZICAR)" -le 3 ]
}

echo "== {{record}} / {{run}} | job ${SLURM_JOB_ID:-none} | $(date)"

# ---------------------------------------------------------------------------- relax
if [ -d relax ] && [ ! -f relax/RELAX_DONE ]; then
  ln -sf ../POTCAR relax/POTCAR
  cd relax
  [ -f POSCAR.start ] || cp POSCAR POSCAR.start      # the prepared start, kept for the parser
  if [ -f OUTCAR ] && has_positions CONTCAR; then cp CONTCAR POSCAR; fi
  n_prev=$(ls OUTCAR.round* 2>/dev/null | wc -l)
  for round in $(seq $((n_prev + 1)) "$MAX_ROUNDS"); do
    echo "-- relax round $round $(date)"
    run_vasp "vasp_round${round}.log"
    cp OUTCAR "OUTCAR.round${round}" 2>/dev/null || true
    if relax_converged "$round"; then
      echo "relaxation converged in round $round"; touch RELAX_DONE; break
    fi
    if has_positions CONTCAR; then cp CONTCAR POSCAR; fi
  done
  cd ..
  if [ ! -f relax/RELAX_DONE ]; then
    echo "relaxation not converged after $MAX_ROUNDS rounds: look at relax/vasp_round*.log" >&2; exit 1
  fi
fi

# --------------------------------------------------------------------------- static
if [ -d static ] && [ ! -f static/STATIC_DONE ]; then
  if [ -n "$STATIC_GEOMETRY" ]; then
    if [ ! -f "$(dirname "$STATIC_GEOMETRY")/RELAX_DONE" ] || ! has_positions "$STATIC_GEOMETRY"; then
      echo "no finished relaxation at $STATIC_GEOMETRY: the static stage is not run" >&2; exit 1
    fi
    cp "$STATIC_GEOMETRY" static/POSCAR
  fi
  ln -sf ../POTCAR static/POTCAR
  cd static
  echo "-- static $(date)"
  run_vasp vasp.log
  if grep -q "General timing" OUTCAR 2>/dev/null; then touch STATIC_DONE; fi
  cd ..
fi
echo "== finished $(date)"
