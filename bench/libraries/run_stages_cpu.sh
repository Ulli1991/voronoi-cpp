#!/bin/bash
# Stage split on one CPU node (docs/library_benchmark.md, "Stages"): voronoi-cpp (OpenMP), voro++ (multithreaded),
# CGAL (Parallel_tag) and geogram (PeriodicDelaunay3d) at 72 threads, each with its run script's environment; every
# driver adds its staged runs after the timed runs. 2097152 and 8388608 points (jittered: 16777216, no 2^23 cube).
#   sbatch -o bench/libraries/results/stages-cpu-%j.jsonl -e <log> bench/libraries/run_stages_cpu.sh <bin dir> <data>
#SBATCH -J libbench_stages_cpu
#SBATCH -p general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=240G
#SBATCH --exclusive
#SBATCH --time=04:00:00
set -uo pipefail
source /etc/profile.d/modules.sh
bin="$1"
data="$2"
export LIBBENCH_COMMIT="$(git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD)"
export GEOGRAM_COMMIT="$(git -C /raven/u/uli/libbench-src/geogram/src rev-parse --short=12 HEAD)"
echo "# host $(hostname), $(lscpu | grep -E '^Model name' | tr -s ' ')" >&2
files() {
    for kind in ${KINDS:-jittered uniform clustered halo bluenoise}; do
        for n in ${SIZES:-2097152 8388608}; do
            [ "$kind" = jittered ] && [ "$n" = 8388608 ] && n=16777216
            echo "$data/points/${kind}_${n}.pts"
        done
    done
}
for pts in $(files); do
    name=$(basename "$pts" .pts)
    echo "# $(date +%T) $name" >&2
    (module purge; module load gcc/15
     export OMP_PROC_BIND=spread OMP_PLACES=cores OMP_NUM_THREADS=72
     for path in warp exact; do
         "$bin/omp/library_bench" build "$pts" --path=$path --repeats=3 \
             --volumes="$data/volumes/voronoi-cpp-${path}-cpu72_${name}.f64" || echo "# FAILED ours $path $name" >&2
     done)
    (module purge; module load gcc/14
     export OMP_PROC_BIND=spread OMP_PLACES=cores OMP_NUM_THREADS=72
     "$bin/voropp_mt_bench" "$pts" --threads=72 --volumes="$data/volumes/voropp-mt-cpu_${name}.f64" ||
         echo "# FAILED voro++ $name" >&2)
    (module purge; module load gcc/14 boost/1.74
     export OMP_PROC_BIND=false
     "$bin/cgal_bench" dt3 "$pts" --threads=72 --repeats=3 --volumes="$data/volumes/cgal-dt3-par-cpu_${name}.f64" ||
         echo "# FAILED cgal $name" >&2)
    (module purge; module load gcc/14
     export OMP_PROC_BIND=false OMP_DYNAMIC=false OMP_NUM_THREADS=72
     for v in pdel pdel-cells; do
         vol=""
         [ $v = pdel-cells ] && vol="--volumes=$data/volumes/geogram-pdel-cpu_${name}.f64"
         "$bin/geogram_bench" "$pts" --variant=$v --threads=72 --repeats=3 $vol || echo "# FAILED geogram $v $name" >&2
     done)
done
echo "# $(date +%T) done" >&2
