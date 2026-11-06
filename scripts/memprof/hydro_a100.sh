#!/bin/bash
# luna-cpp cases, one group per job, one A100: scripts/memprof/hydro_a100.sh <root> <out> <group>
#SBATCH -J memprof_hydro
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
export ROOT="$1" OUT="$2"; group="$3"
mkdir -p "$OUT"
source "$ROOT/voronoi-cpp/scripts/memprof/run_one.sh"
H="$ROOT/luna-cpp/build/hydro_sedov"
hostname; nvidia-smi -L
track() { local name="$1"; shift; "$H" "$@" --memory | grep -E "^(memory|  |run|throughput|fallbacks)" >"$OUT/$name.txt"; }
case "$group" in
two40)
    prof h256_2p_40 "$H" 256 jittered --moving --integrator=two-pass --steps=40
    prof h256_1p_40 "$H" 256 jittered --moving --integrator=one-pass --steps=40
    prof h256_static_40 "$H" 256 jittered --steps=40
    track track_h256_2p_40 256 jittered --moving --integrator=two-pass --steps=40
    prof h128_2p_40 "$H" 128 jittered --moving --integrator=two-pass --steps=40
    ;;
tend)
    prof h256_2p_end "$H" 256 jittered --moving --integrator=two-pass
    ;;
prec)
    prof h240_mixed_2p "$H" 240 jittered --moving --integrator=two-pass --precision=mixed --steps=40
    track track_h240_mixed_2p 240 jittered --moving --integrator=two-pass --precision=mixed --steps=40
    prof h256_grad32_2p "$H" 256 jittered --moving --integrator=two-pass --precision=grad32 --steps=40
    prof h256_flux32_2p "$H" 256 jittered --moving --integrator=two-pass --precision=flux32 --steps=40
    prof h256_mixed_1p "$H" 256 jittered --moving --integrator=one-pass --precision=mixed --steps=40
    prof h256_mixed_2p "$H" 256 jittered --moving --integrator=two-pass --precision=mixed --steps=40
    ;;
presets256)
    for p in grad16 geo32 riemann32 mixed16 low lowweights weight32 weight64; do
        prof h256_${p}_2p "$H" 256 jittered --moving --integrator=two-pass --precision=$p --steps=20
    done
    ;;
presets128)
    for p in default grad32 flux32 grad16 geo32 riemann32 mixed mixed16 low lowweights weight32 weight64; do
        prof h128_${p}_2p "$H" 128 jittered --moving --integrator=two-pass --precision=$p --steps=20
    done
    ;;
forced)
    MEMPROF_FORCE_REBUILD=4 prof h256_forced_2p "$H" 256 jittered --moving --integrator=two-pass --steps=8
    MEMPROF_FORCE_REBUILD=4 prof h256_forced_1p "$H" 256 jittered --moving --integrator=one-pass --steps=8
    ;;
esac
