#!/bin/bash
# compute voronoi/atom (voro++) timing: 1 MPI rank and 72 MPI ranks (one Xeon 8360Y node) on the four LJ states.
#SBATCH -J lmptime
#SBATCH -p general
#SBATCH -N 1 --ntasks=72 --cpus-per-task=1 --exclusive
#SBATCH -t 00:30:00
#SBATCH --mem=200G
#SBATCH -o /raven/u/uli/libbench-src/lammps-runs/time-cpu-%j.log
module purge; module load gcc/14; module load openmpi/5.0
export OMP_NUM_THREADS=1
LMP=/raven/u/uli/libbench-src/lammps-build-cpu/lmp
IN=/raven/u/uli/voronoi-cpp-lammps-scout/scripts/lammps_scout/in.time
cd /raven/u/uli/libbench-src/lammps-runs/states
lscpu | grep -E "Model name|^CPU\(s\)|MHz"
for s in solid40 liquid40 solid80 liquid80; do
  for np in 72 1; do
    srun -n $np --cpu-bind=cores $LMP -in $IN -var data ${s}_step50.data -log time_${s}_np${np}_${SLURM_JOB_ID}.log -screen none
    echo "== $s np $np"; grep -E "^Loop time|^Output|^Pair|^Comm" time_${s}_np${np}_${SLURM_JOB_ID}.log
  done
done
