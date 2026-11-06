#!/bin/bash
# Compile the two trees after configure on the login node:
#   sbatch -o <dir>/build-%j.out scripts/memprof/build.sh <root>
#SBATCH -J memprof_build
#SBATCH -p gpudev,gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial
root="$1"
cmake --build "$root/voronoi-cpp/build" -j6 --target voronoi_bench distortion_test &
cmake --build "$root/luna-cpp/build" -j6 --target luna_hydro_sedov &
wait
ls -la "$root/voronoi-cpp/build/voronoi_bench" "$root/voronoi-cpp/build/distortion_test" "$root/luna-cpp/build/hydro_sedov"
