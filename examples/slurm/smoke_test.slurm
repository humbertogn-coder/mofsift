#!/bin/bash
# A small test of a mofsift installation on a cluster: four structures, about two minutes, two cores.
#
#   sbatch --account=YOUR_ACCOUNT examples/slurm/smoke_test.slurm
#
# It can also be run without Slurm:  bash examples/slurm/smoke_test.slurm
# Set MOFSIFT_ENV to the virtual environment; without it, the mofsift on the PATH is used.
#SBATCH --job-name=mofsift-smoke
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=mofsift-smoke-%j.out
set -euo pipefail

if [ -n "${MOFSIFT_ENV:-}" ]; then
  source "$MOFSIFT_ENV/bin/activate"
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"

folder="mofsift_smoke_${SLURM_JOB_ID:-local_$$}"
echo "host $(hostname), $(python --version), folder $folder"
mofsift example "$folder"
mofsift doctor "$folder/example.yaml"
mofsift run "$folder/example.yaml"
mofsift validate "$folder/export/example_cifs"
echo "smoke test: done. Pore geometry and xTB ran only if pyzeo and tblite are installed (see above)."
