#!/bin/bash
# Precision study (research_notes/precision_2026-11-02.md) on one A100:
#   sbatch -o <logs>/precision-<mode>-%j.out scripts/precision_a100.sh <mode>
# Builds (absolute paths, environment overrides):
#   MAIN   main 57201bc (voronoi_bench, hydro_sedov)
#   STUDY  this branch, VORONOI_FLOAT_CUTS off (main's warp kernel; dumps)
#   FCUT   this branch, VORONOI_FLOAT_CUTS on
# Modes:
#   clip         rebuild 2.1M, six inputs, MAIN / STUDY / FCUT interleaved
#                (two rounds), cell dumps compared, check_cells, step --verify
#   hydro128     hydro_sedov 128^3, 40 steps, static and moving, every variant
#                interleaved with MAIN (two rounds)
#   static256, moving256   the same at 256^3, 20 steps, one round
#   acc_static, acc_moving  whole Sedov 128^3 per variant, final snapshot,
#                analysis (scripts/hydro_sedov_compare.py); acc_moving also
#                runs LUNA FP64 and recon32 (Pallas) at 128^3
#   ncu          Nsight Compute DRAM bytes and time of the hydro kernels
#SBATCH -J precision
#SBATCH -p gpu1,gpudev
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=120G
#SBATCH --time=00:15:00
set -uo pipefail
source /etc/profile.d/modules.sh
mode="${1:?mode}"
root=/raven/u/uli/voronoi-cpp/build-precision
MAIN="${MAIN:-$root/main}"
STUDY="${STUDY:-$root/study}"
FCUT="${FCUT:-$root/fcut}"
out="${OUT:-$root/runs}"
repo="$(pwd)"
luna_dir="${LUNA_DIR:-/raven/u/uli/LUNA}"
luna_env="${LUNA_ENV:-$HOME/jax-env}"
variants="${VARIANTS:-d64 geo32 g32 r32 r32s h16 h16s h16sf}"
mkdir -p "$out"
nvidia-smi -L
module purge
module load gcc/14 cuda/13.0 cmake hdf5-serial

ours() {  # ours <bin dir> <args...>
    local bin="$1"
    shift
    "$bin/hydro_sedov" "$@" | grep -vE "^  "
}

luna() {  # luna <nx> <run dir> [Config overrides]: ORDER=1 HLLC minmod FP64 Pallas
    local nx="$1" dir="$2"
    shift 2
    (module purge; module load gcc/13 cuda/12
     cd "$luna_dir" && "$luna_env/bin/python" -u -m scripts.validation.runs.sedov3d_run nx="$nx" ORDER=1 LIMITER=0 \
        riemann_solver=hllc enable_x64=1 output_dir="$dir" n_snaps=1 hydro_kernel=pallas "$@" 2>&1 |
        grep -E "Sedov 3D|perf =|Performance|Total steps|Total runtime|Error|error|recon")
}

analyse() {  # analyse <png> <label=dir>...
    (module purge; module load gcc/13 cuda/12
     "$luna_env/bin/python" "$repo/scripts/hydro_sedov_compare.py" "$@" | grep -E "final|10000.0")
}

if [[ "$mode" == clip ]]; then
    kinds="jittered uniform clustered halo lattice wave"
    for kind in $kinds; do
        for round in 1 2; do
            for v in MAIN STUDY FCUT; do
                echo "== $v rebuild $kind round $round"
                "${!v}/voronoi_bench" rebuild 2097152 "$kind" warp 5 --no-check | grep -E "^warp"
            done
        done
    done
    for kind in $kinds; do
        for v in STUDY FCUT; do
            echo "== $v check+dump $kind"
            "${!v}/voronoi_bench" rebuild 2097152 "$kind" warp 1 --dump="$out/dump_${v}_$kind.bin" | grep -vE "^  "
        done
        echo "== compare STUDY FCUT $kind"
        "$FCUT/voronoi_bench" compare "$out/dump_STUDY_$kind.bin" "$out/dump_FCUT_$kind.bin"
        rm -f "$out/dump_STUDY_$kind.bin" "$out/dump_FCUT_$kind.bin"
    done
    for kind in $kinds; do
        echo "== FCUT verify $kind"
        "$FCUT/voronoi_bench" step 262144 "$kind" 0.3 3 --verify | grep -E "^start|verify"
    done
    for v in MAIN FCUT; do
        echo "== $v step 2097152 jittered 0.03 (start time)"
        "${!v}/voronoi_bench" step 2097152 jittered 0.03 3 | grep -E "^start"
    done
elif [[ "$mode" == clip2 ]]; then
    # FCUT2 (VORONOI_FLOAT_CUTS_LEVEL=2) against MAIN and FCUT, and its cells against STUDY's.
    FCUT2="${FCUT2:-$root/fcut2}"
    kinds="jittered uniform clustered halo lattice wave"
    for kind in $kinds; do
        for round in 1 2; do
            for v in MAIN FCUT FCUT2; do
                echo "== $v rebuild $kind round $round"
                "${!v}/voronoi_bench" rebuild 2097152 "$kind" warp 5 --no-check | grep -E "^warp"
            done
        done
    done
    for kind in $kinds; do
        for v in STUDY FCUT2; do
            "${!v}/voronoi_bench" rebuild 2097152 "$kind" warp 1 --no-check --dump="$out/dump2_${v}_$kind.bin" > /dev/null
        done
        echo "== compare STUDY FCUT2 $kind"
        "$FCUT/voronoi_bench" compare "$out/dump2_STUDY_$kind.bin" "$out/dump2_FCUT2_$kind.bin"
        rm -f "$out/dump2_STUDY_$kind.bin" "$out/dump2_FCUT2_$kind.bin"
    done
elif [[ "$mode" == hydro128 || "$mode" == static256 || "$mode" == moving256 ]]; then
    n=128 steps=40 rounds="1 2" meshes="static moving"
    [[ "$mode" == static256 ]] && n=256 steps=20 rounds=1 meshes=static
    [[ "$mode" == moving256 ]] && n=256 steps=20 rounds=1 meshes=moving
    for mesh in $meshes; do
        flag=""
        [[ "$mesh" == moving ]] && flag=--moving
        for round in $rounds; do
            echo "== MAIN n=$n $mesh round $round"
            ours "$MAIN" $n jittered $flag --steps=$steps --memory | grep -E "^(run|phases|memory: phase=steps|conservation)"
            for p in ${PRECISIONS:-main $variants}; do
                echo "== STUDY $p n=$n $mesh round $round"
                ours "$STUDY" $n jittered $flag --steps=$steps --memory --precision=$p | grep -E "^(run|phases|memory: phase=steps|conservation)"
            done
        done
    done
elif [[ "$mode" == acc_static || "$mode" == acc_moving ]]; then
    mesh=static flag=""
    [[ "$mode" == acc_moving ]] && mesh=moving flag=--moving
    runs=()
    echo "== MAIN 128^3 $mesh whole run"
    ours "$MAIN" 128 jittered $flag --snapshots=1 --out="$out/acc_${mesh}_MAIN" | grep -E "^(run|fallbacks|conservation|phases)"
    runs+=("MAIN=$out/acc_${mesh}_MAIN")
    for p in ${PRECISIONS:-$variants}; do
        echo "== STUDY $p 128^3 $mesh whole run"
        ours "$STUDY" 128 jittered $flag --snapshots=1 --precision=$p --out="$out/acc_${mesh}_$p" | grep -E "^(run|fallbacks|conservation|phases)"
        runs+=("$p=$out/acc_${mesh}_$p")
    done
    if [[ "$mode" == acc_moving ]]; then
        for r32 in 0 1; do
            echo "== LUNA 128^3 hydro_recon32=$r32"
            luna 128 "$out/luna128_recon32_$r32" hydro_recon32=$r32
            runs+=("luna_recon32_$r32=$out/luna128_recon32_$r32")
        done
    fi
    echo "== analysis"
    analyse "$out/acc_$mesh.png" "${runs[@]}"
elif [[ "$mode" == freestream ]]; then
    # A uniform state moving at 500 km/s (Mach 43), 40 steps, no blast.
    "$STUDY/hydro_test" | grep -cE "^ok" ; "$STUDY/hydro_test" | grep -E "FAIL" | head
    for mesh in static moving; do
        flag=""
        [[ "$mesh" == moving ]] && flag=--moving
        for p in main $variants; do
            echo "== STUDY $p free stream $mesh"
            ours "$STUDY" 128 jittered $flag --no-blast --bulk=500 --steps=40 --precision=$p | grep -E "^(free_stream|conservation)"
        done
    done
elif [[ "$mode" == ncu ]]; then
    which dcgmi && dcgmi profile --pause; echo "dcgmi pause: $?"
    # One run per build; the kernels of steps 6-8 (skip the first launches).
    for p in ${PRECISIONS:-main r32 h16 h16sf}; do
        for flag in "" --moving; do
            echo "== ncu $p ${flag:-static}"
            /mpcdf/soft/SLE_15/packages/x86_64/nsight_compute/2026/ncu --target-processes all \
                --print-kernel-base demangled --launch-skip 60 --launch-count 120 \
                --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,l1tex__t_bytes.sum,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__inst_executed.sum,sm__inst_executed_pipe_fp64.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct \
                --csv --page raw "$STUDY/hydro_sedov" ${NCU_N:-128} jittered $flag --steps=20 --precision=$p \
                > "$out/ncu_${p}_${flag:-static}_${NCU_N:-128}.csv" 2> "$out/ncu_${p}_${flag:-static}.err"
            grep -c '"' "$out/ncu_${p}_${flag:-static}_${NCU_N:-128}.csv"
            tail -3 "$out/ncu_${p}_${flag:-static}.err"
        done
    done
fi
