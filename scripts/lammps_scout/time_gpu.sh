#!/bin/bash
# voronoi-cpp on one A100: build of step 0, update to steps 10, 40, 50 (+ update_cells), and the perfect lattices.
#SBATCH -J lmpgpu
#SBATCH -p gpu1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=18 --gres=gpu:a100:1
#SBATCH -t 00:15:00
#SBATCH --mem=120G
#SBATCH -o /raven/u/uli/libbench-src/lammps-runs/time-gpu-%j.log
module purge; module load gcc/14; module load cuda/13.0
BIN=/raven/u/uli/libbench-src/lammps-runs/lammps_voronoi_cuda
cd /raven/u/uli/libbench-src/lammps-runs/states
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.applications.graphics,driver_version --format=csv
(while true; do nvidia-smi --query-gpu=clocks.sm,utilization.gpu --format=csv,noheader; sleep 2; done) > clocks_${SLURM_JOB_ID}.txt &
for s in solid40 liquid40 solid80 liquid80; do
  echo "== $s"; $BIN gpu_$s 3 ${s}_step0.dump ${s}_step10.dump ${s}_step40.dump ${s}_step50.dump
done
for s in solid40 solid32 liquid40; do echo "== ${s} lattice"; $BIN gpu_${s}_lattice 3 ${s}_lattice.dump; done
kill %1; sort clocks_${SLURM_JOB_ID}.txt | uniq -c | sort -rn | head -5
