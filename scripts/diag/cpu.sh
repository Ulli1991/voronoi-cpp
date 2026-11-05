#!/bin/bash
# CPU batch wrapper: sbatch -o <log> scripts/diag/cpu.sh <script> [args]; runs under a copy of the binary in BIN.
#SBATCH -J d1d
#SBATCH -p general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH --time=00:30:00
source /etc/profile.d/modules.sh
module purge
module load gcc/15
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-36} OMP_PROC_BIND=spread OMP_PLACES=cores
hostname
"$@"
