#!/bin/bash
# The library's size scan (paper/scripts/throughput_vs_n_a100.sh, unchanged) in one gpu1 job: builds library_bench,
# voronoi_bench and paper_trajectory as paper/scripts/build_cuda.sh does, then runs the pieces submit_sweep.sh splits into
# 15-minute jobs (32³ to 128³; 256³; 128³ at 0.01 and 1 spacings) one after the other. Records in
# paper/data/raw/sweep-<job>.jsonl, cell checks in paper/data/raw/check-<job>.txt, clocks in paper/data/clocks/.
#   sbatch -o paper/data/raw/sweep-%j.jsonl -e paper/logs/sweep-%j.err scripts/size_scan_a100.sh <bin root> <data dir>
#SBATCH -J size_scan
#SBATCH -p gpu1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=03:00:00
set -uo pipefail
source /etc/profile.d/modules.sh
module purge
module load gcc/14 cuda/13.0 cmake
root="$(git rev-parse --show-toplevel)"
commit="$(git -C "$root" log -1 --format=%h -- src bench CMakeLists.txt)$(git -C "$root" diff --quiet HEAD -- src bench || echo +local)"
bin="$1/$commit"
data="$2"
flags=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/u/uli/kokkos-src/bin/nvcc_wrapper
    -DKokkos_DIR=/u/uli/kokkos-cuda/lib64/cmake/Kokkos -DBUILD_TESTING=OFF)
cmake -S "$root" -B "$root/build-paper-cuda" "${flags[@]}" >/dev/null 2>&1
cmake --build "$root/build-paper-cuda" -j 18 --target library_bench voronoi_bench >&2
cmake -S "$root/paper/bench" -B "$root/build-paper-cuda/paper" "${flags[@]}" >/dev/null 2>&1
cmake --build "$root/build-paper-cuda/paper" -j 18 >&2
mkdir -p "$bin"
cp "$root"/build-paper-cuda/{library_bench,voronoi_bench} "$root/build-paper-cuda/paper/paper_trajectory" "$bin/"
echo "# binaries $bin" >&2
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.applications.graphics --format=csv,noheader >&2
SIZES="32768 262144 2097152" bash paper/scripts/throughput_vs_n_a100.sh "$bin" "$data"
SIZES="16777216" bash paper/scripts/throughput_vs_n_a100.sh "$bin" "$data"
SIZES="2097152" PATHS=none SPACINGS="0.01 1" bash paper/scripts/throughput_vs_n_a100.sh "$bin" "$data"
echo "# scan done" >&2
