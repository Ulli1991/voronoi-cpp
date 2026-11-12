#!/bin/bash
# LJ states (solid near melting, liquid) at 40^3 and 80^3 fcc unit cells, 72 MPI ranks (a gpu1 node: same Xeon 8360Y).
#SBATCH -J lmpprep
#SBATCH -p gpu1
#SBATCH -N 1 --ntasks=72 --cpus-per-task=1 --gres=gpu:a100:4
#SBATCH -t 00:15:00
#SBATCH --mem=400G
#SBATCH -o /raven/u/uli/libbench-src/lammps-runs/prep-%j.log
module purge; module load gcc/14; module load openmpi/5.0
export OMP_NUM_THREADS=1
LMP=/raven/u/uli/libbench-src/lammps-build-cpu/lmp
IN=/raven/u/uli/voronoi-cpp-lammps-scout/scripts/lammps_scout/in.prep
mkdir -p /raven/u/uli/libbench-src/lammps-runs/states && cd /raven/u/uli/libbench-src/lammps-runs/states
lscpu | grep -E "Model name|^CPU\(s\)"
for nc in 40 80; do
  srun $LMP -in $IN -var rho 1.05 -var T 1.0 -var Tstart 2.0 -var nc $nc -var neq 2000 -var tag solid$nc -log solid$nc.log -screen none
  srun $LMP -in $IN -var rho 0.8442 -var T 1.5 -var Tstart 3.0 -var nc $nc -var neq 4000 -var tag liquid$nc -log liquid$nc.log -screen none
done
srun -n 8 $LMP -in $IN -var rho 1.05 -var T 1.0 -var Tstart 2.0 -var nc 32 -var neq 0 -var tag solid32 -log solid32.log -screen none
ls -la
