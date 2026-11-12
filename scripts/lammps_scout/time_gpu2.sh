#!/bin/bash
# Second A100 job: phase times of the LJ states (5 repeats) and voronoi_bench reference runs at the same sizes.
#SBATCH -J lmpgpu2
#SBATCH -p gpu1
#SBATCH -N 1 --ntasks=1 --cpus-per-task=18 --gres=gpu:a100:1
#SBATCH -t 00:15:00
#SBATCH --mem=120G
#SBATCH -o /raven/u/uli/libbench-src/lammps-runs/time-gpu2-%j.log
module purge; module load gcc/14; module load cuda/13.0
R=/raven/u/uli/libbench-src/lammps-runs
cd $R/states
nvidia-smi --query-gpu=name,clocks.sm,clocks.applications.graphics,driver_version --format=csv
(while true; do nvidia-smi --query-gpu=clocks.sm,utilization.gpu --format=csv,noheader; sleep 1; done) > clocks2_${SLURM_JOB_ID}.txt &
for s in solid40 liquid40 solid80 liquid80; do
  echo "== $s"; $R/lammps_voronoi_cuda gpu2_$s 5 ${s}_step0.dump ${s}_step10.dump ${s}_step40.dump ${s}_step50.dump
done
echo "== solid40 lattice"; $R/lammps_voronoi_cuda gpu2_solid40_lattice 3 solid40_lattice.dump
echo "== bench"; $R/voronoi_bench_cuda rebuild 2048000 fcc@0.1 5
$R/voronoi_bench_cuda rebuild 2097152 jittered 5
$R/voronoi_bench_cuda rebuild 2097152 uniform 5
$R/voronoi_bench_cuda step 2097152 jittered 0.1 10
kill %1; sort clocks2_${SLURM_JOB_ID}.txt | uniq -c | sort -rn | head -5
