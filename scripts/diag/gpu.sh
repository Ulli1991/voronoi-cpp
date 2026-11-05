#!/bin/bash
# GPU batch wrapper on one A100: sbatch -o <log> scripts/diag/gpu.sh <build|script> [args]
#SBATCH -J d1dg
#SBATCH -p gpu1,gpudev
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60G
#SBATCH --time=00:15:00
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial
R=/raven/u/uli/voronoi-cpp/.claude/worktrees/agent-aba27d33a186b54fa
B=/raven/u/uli/voronoi-cpp/build-1ddiag
hostname
if [[ "$1" == build ]]; then
  [[ -f $B/cuda/CMakeCache.txt ]] || cmake -S $R -B $B/cuda -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/u/uli/kokkos-cuda -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper | tail -2
  make -C $B/cuda -j18 ${2:-hydro_1d} 2>&1 | tail -3
  shift 2
fi
[[ $# -gt 0 ]] && "$@"
